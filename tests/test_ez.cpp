#include "mpqr.hpp"
#include "utils.hpp"

#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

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

int main() {
    try {
        constexpr int m = 5;
        constexpr int n = 2;

        // Fixed 5-by-2 full-rank matrix in column-major order:
        // [ 1.0   2.0 ]
        // [ 2.0  -1.0 ]
        // [ 3.0   0.5 ]
        // [ 4.0   3.0 ]
        // [ 5.0  -2.0 ]
        const std::vector<double> A = {
            1.0, 2.0, 3.0, 4.0, 5.0,
            2.0, -1.0, 0.5, 3.0, -2.0
        };

        mpqr::MpqrOptions options;
        options.sketch_rows = 8;

        mpqr::output::begin_csv(m, n,
                                std::numeric_limits<double>::quiet_NaN());

        std::cerr << "Running the fixed 5-by-2 CUDA smoke test...\n"
                  << "m=" << m << ", n=" << n
                  << ", sweeps=" << options.max_sweeps
                  << ", CUDA device=" << options.cuda_device << '\n';

        CUDA_CHECK(cudaSetDevice(options.cuda_device));
        mpqr::detail::DeviceBuffer<double> A_device(A.size());
        CUDA_CHECK(cudaMemcpy(A_device.get(),
                              A.data(),
                              A.size() * sizeof(double),
                              cudaMemcpyHostToDevice));

        const mpqr::MpqrConditionHistory history =
            mpqr::run_mpqr(A_device.get(), m, n, options);
        print_history(history);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
