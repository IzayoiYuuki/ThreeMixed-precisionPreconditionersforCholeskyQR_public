#include "sketch_matrix.hpp"
#include "utils.hpp"

namespace mpqr {
namespace detail {
namespace {

template <typename SketchMatrix>
struct RCQRWorkspace {
    RCQRWorkspace(CudaContext& context,
                  int m,
                  int n,
                  int sketch_rows,
                  std::uint64_t sketch_seed)
        : X(checked_matrix_size(m, n, "RCQR X")),
          sketched_matrix(checked_matrix_size(sketch_rows,
                                              n,
                                              "RCQR sketched matrix")),
          tau(static_cast<std::size_t>(n)),
          info(1),
          status(1),
          sketch(context,
                 sketch_rows,
                 m,
                 n,
                 sketch_seed,
                 X.get(),
                 sketched_matrix.get()) {
        CUSOLVER_CHECK(cusolverDnDgeqrf_bufferSize(context.solver.get(),
                                                   sketch_rows,
                                                   n,
                                                   sketched_matrix.get(),
                                                   sketch_rows,
                                                   &geqrf_lwork));
        geqrf_work.allocate(static_cast<std::size_t>(geqrf_lwork));
    }

    DeviceBuffer<double> X;
    DeviceBuffer<double> sketched_matrix;
    DeviceBuffer<double> tau;
    DeviceBuffer<double> geqrf_work;
    DeviceBuffer<int> info;
    DeviceBuffer<int> status;
    SketchMatrix sketch;
    int geqrf_lwork = 0;
};

template <typename SketchMatrix>
void RCQR_preconditioner(CudaContext& context,
                         int n,
                         int sketch_rows,
                         const char* method,
                         const char* sketch_description,
                         int status_base,
                         RCQRWorkspace<SketchMatrix>& workspace,
                         int sweep) {
#ifndef GETTIME
    (void)sketch_description;
    (void)sweep;
#endif
    CUDA_CHECK(cudaMemsetAsync(workspace.status.get(),
                               0,
                               sizeof(int),
                               context.stream.get()));

#ifdef GETTIME
    context.timer.start(context.stream.get());
#endif
    workspace.sketch.apply(context);
#ifdef GETTIME
    mpqr::output::sketch_timing(method, sweep,
                         sketch_description,
                         context.timer.stop(context.stream.get()));
    context.timer.start(context.stream.get());
#endif

    CUSOLVER_CHECK(cusolverDnDgeqrf(context.solver.get(),
                                    sketch_rows,
                                    n,
                                    workspace.sketched_matrix.get(),
                                    sketch_rows,
                                    workspace.tau.get(),
                                    workspace.geqrf_work.get(),
                                    workspace.geqrf_lwork,
                                    workspace.info.get()));
    record_cusolver_info(context,
                         workspace.info.get(),
                         workspace.status.get(),
                         status_base);

#ifdef GETTIME
    mpqr::output::timing(method, sweep,
                         "step 2 (FP64 QR; R kept in geqrf output)",
                         context.timer.stop(context.stream.get()));
#else
    (void)method;
#endif
}

template <typename SketchMatrix>
AlgorithmHistory run_RCQR_impl(
    CudaContext& context,
    const double* A_device,
    int m,
    int n,
    int sketch_rows,
    std::uint64_t sketch_seed,
    int max_sweeps,
    double initial_condition,
    ConditionNumberWorkspace& condition_workspace,
    FactorizationCheckWorkspace& check_workspace,
    const char* method,
    const char* sketch_description,
    int status_base) {
    const std::size_t mn = checked_matrix_size(m, n, "RCQR input matrix");
    AlgorithmHistory history{
        std::vector<double>(static_cast<std::size_t>(max_sweeps) + 1,
                            initial_condition),
        std::vector<double>(static_cast<std::size_t>(max_sweeps) + 1, 0.0)};
    if (max_sweeps == 0) {
        return history;
    }

    RCQRWorkspace<SketchMatrix> workspace(
        context, m, n, sketch_rows, sketch_seed);
    CUDA_CHECK(cudaMemcpyAsync(workspace.X.get(),
                               A_device,
                               mn * sizeof(double),
                               cudaMemcpyDeviceToDevice,
                               context.stream.get()));
    reset_accumulated_r(context, check_workspace, n);

    for (int sweep = 1; sweep <= max_sweeps; ++sweep) {
        RCQR_preconditioner(context,
                            n,
                            sketch_rows,
                            method,
                            sketch_description,
                            status_base,
                            workspace,
                            sweep);
        // GEQRF stores R in the upper triangle. TRSM and accumulation use it
        // directly with the sketch leading dimension.
        right_divide_upper_triangular(context,
                                      workspace.X.get(),
                                      workspace.sketched_matrix.get(),
                                      m,
                                      n,
                                      sketch_rows,
                                      method,
                                      sweep);
        accumulate_upper_triangular_r(context,
                                      workspace.sketched_matrix.get(),
                                      sketch_rows,
                                      n,
                                      check_workspace,
                                      method,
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
                                                method,
                                                sweep);
        history.condition_number[static_cast<std::size_t>(sweep)] =
            condition_number_2norm(context,
                                   workspace.X.get(),
                                   m,
                                   n,
                                   condition_workspace,
                                   workspace.status.get(),
                                   method,
                                   sweep);
    }
    return history;
}

} // namespace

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
    FactorizationCheckWorkspace& check_workspace) {
    return run_RCQR_impl<SignSketch<double>>(
        context,
        A_device,
        m,
        n,
        sketch_rows,
        sketch_seed,
        max_sweeps,
        initial_condition,
        condition_workspace,
        check_workspace,
        "RCQR_Sign",
        "FP64 sparse-sign S*X with custom CUDA SpMM",
        5000);
}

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
    FactorizationCheckWorkspace& check_workspace) {
    return run_RCQR_impl<GaussianSketch<double>>(
        context,
        A_device,
        m,
        n,
        sketch_rows,
        sketch_seed,
        max_sweeps,
        initial_condition,
        condition_workspace,
        check_workspace,
        "RCQR_Gaussian",
        "FP64 Gaussian S*X with cuBLAS GEMM",
        5100);
}

} // namespace detail
} // namespace mpqr
