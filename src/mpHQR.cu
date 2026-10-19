#include "utils.hpp"

namespace mpqr {
namespace detail {
namespace {

__global__ void extract_upper_triangle_float_to_double_kernel(
    const float* qr_single,
    int qr_leading_dimension,
    double* R,
    int n) {
    const std::size_t count = static_cast<std::size_t>(n) * n;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                             threadIdx.x;
         index < count;
         index += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        const int row = static_cast<int>(index % static_cast<std::size_t>(n));
        const int col = static_cast<int>(index / static_cast<std::size_t>(n));
        R[index] = row <= col
                       ? static_cast<double>(
                             qr_single[static_cast<std::size_t>(row) +
                                       static_cast<std::size_t>(col) *
                                           qr_leading_dimension])
                       : 0.0;
    }
}

struct MpHQRWorkspace {
    MpHQRWorkspace(CudaContext& context, int m, int n)
        : X(checked_matrix_size(m, n, "mpHQR X")),
          qr_single(checked_matrix_size(m,
                                        n,
                                        "mpHQR single QR input")),
          R(checked_matrix_size(n, n, "mpHQR R")),
          tau(static_cast<std::size_t>(n)),
          info(1),
          status(1) {
        CUSOLVER_CHECK(cusolverDnSgeqrf_bufferSize(context.solver.get(),
                                                   m,
                                                   n,
                                                   qr_single.get(),
                                                   m,
                                                   &geqrf_lwork));
        geqrf_work.allocate(static_cast<std::size_t>(geqrf_lwork));
    }

    DeviceBuffer<double> X;
    DeviceBuffer<float> qr_single;
    DeviceBuffer<double> R;
    DeviceBuffer<float> tau;
    DeviceBuffer<float> geqrf_work;
    DeviceBuffer<int> info;
    DeviceBuffer<int> status;
    int geqrf_lwork = 0;
};

void mpHQR_preconditioner(CudaContext& context,
                         const double* X,
                         int m,
                         int n,
                         MpHQRWorkspace& workspace,
                         int sweep) {
#ifndef GETTIME
    (void)sweep;
#endif
    const std::size_t mn =
        checked_matrix_size(m, n, "mpHQR input");
    const std::size_t nn =
        checked_matrix_size(n, n, "mpHQR R extraction");
    CUDA_CHECK(cudaMemsetAsync(workspace.status.get(),
                               0,
                               sizeof(int),
                               context.stream.get()));

#ifdef GETTIME
    context.timer.start(context.stream.get());
#endif

    cast_double_to_float(context, X, workspace.qr_single.get(), mn);

    // GEQRF is a Householder QR factorization. It stores the FP32 R factor in
    // the upper triangle of qr_single and the Householder vectors below it.
    CUSOLVER_CHECK(cusolverDnSgeqrf(context.solver.get(),
                                    m,
                                    n,
                                    workspace.qr_single.get(),
                                    m,
                                    workspace.tau.get(),
                                    workspace.geqrf_work.get(),
                                    workspace.geqrf_lwork,
                                    workspace.info.get()));
    record_cusolver_info(context,
                         workspace.info.get(),
                         workspace.status.get(),
                         5400);

    extract_upper_triangle_float_to_double_kernel<<<kernel_blocks(nn),
                                                     256,
                                                     0,
                                                     context.stream.get()>>>(
        workspace.qr_single.get(), m, workspace.R.get(), n);
    CUDA_CHECK(cudaGetLastError());

#ifdef GETTIME
    mpqr::output::timing("mpHQR", sweep,
                         "step 1 (FP64->FP32 + FP32 Householder QR + FP32->FP64 R)",
                         context.timer.stop(context.stream.get()));
#endif
}

} // namespace

AlgorithmHistory run_mpHQR(
    CudaContext& context,
    const double* A_device,
    int m,
    int n,
    int max_sweeps,
    double initial_condition,
    ConditionNumberWorkspace& condition_workspace,
    FactorizationCheckWorkspace& check_workspace) {
    const std::size_t mn =
        checked_matrix_size(m, n, "mpHQR input matrix");
    AlgorithmHistory history{
        std::vector<double>(static_cast<std::size_t>(max_sweeps) + 1,
                            initial_condition),
        std::vector<double>(static_cast<std::size_t>(max_sweeps) + 1, 0.0)};
    if (max_sweeps == 0) {
        return history;
    }

    MpHQRWorkspace workspace(context, m, n);
    CUDA_CHECK(cudaMemcpyAsync(workspace.X.get(),
                               A_device,
                               mn * sizeof(double),
                               cudaMemcpyDeviceToDevice,
                               context.stream.get()));
    reset_accumulated_r(context, check_workspace, n);

    for (int sweep = 1; sweep <= max_sweeps; ++sweep) {
        mpHQR_preconditioner(context,
                            workspace.X.get(),
                            m,
                            n,
                            workspace,
                            sweep);
        right_divide_upper_triangular(context,
                                      workspace.X.get(),
                                      workspace.R.get(),
                                      m,
                                      n,
                                      n,
                                      "mpHQR",
                                      sweep);
        accumulate_upper_triangular_r(context,
                                      workspace.R.get(),
                                      n,
                                      n,
                                      check_workspace,
                                      "mpHQR",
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
                                                 "mpHQR",
                                                 sweep);
        history.condition_number[static_cast<std::size_t>(sweep)] =
            condition_number_2norm(context,
                                   workspace.X.get(),
                                   m,
                                   n,
                                   condition_workspace,
                                   workspace.status.get(),
                                   "mpHQR",
                                   sweep);
    }

    return history;
}

} // namespace detail
} // namespace mpqr
