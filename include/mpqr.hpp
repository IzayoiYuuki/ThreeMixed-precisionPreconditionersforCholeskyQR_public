#ifndef MPQR_HPP
#define MPQR_HPP

#include <cstdint>
#include <vector>

namespace mpqr {

struct MpqrOptions {
    int max_sweeps = 5;
    double shift = 1.0e-15;
    int cuda_device = 0;
    double mp_shift = 1.0e-6;
    int sketch_rows = 0; // 0 selects 2*n for both sketch types.
    std::uint64_t sketch_seed = 0;
};

struct MpqrConditionHistory {
    std::vector<double> SCQR;
    std::vector<double> mpSCQR;
    std::vector<double> mpEVDQR;
    std::vector<double> LUCQR;
    std::vector<double> mpLUCQR;
    std::vector<double> mpHQR;
    std::vector<double> RCQR_sign;
    std::vector<double> mpRCQR_sign;
    std::vector<double> RCQR_gaussian;
    std::vector<double> mpRCQR_gaussian;

    // At sweep k, the corresponding value is the relative reconstruction
    // error norm_2(X_k*R_k...R_1 - A)/norm_2(A), with value 0 at sweep 0.
    std::vector<double> SCQR_residual;
    std::vector<double> mpSCQR_residual;
    std::vector<double> mpEVDQR_residual;
    std::vector<double> LUCQR_residual;
    std::vector<double> mpLUCQR_residual;
    std::vector<double> mpHQR_residual;
    std::vector<double> RCQR_sign_residual;
    std::vector<double> mpRCQR_sign_residual;
    std::vector<double> RCQR_gaussian_residual;
    std::vector<double> mpRCQR_gaussian_residual;
};

// A_device_col_major must point to an m-by-n real FP64 matrix stored in
// column-major order on options.cuda_device. The input matrix is read but not
// modified. All algorithm paths run on the device; only scalar condition
// numbers and relative reconstruction errors are copied to the host.
MpqrConditionHistory run_mpqr(
    const double* A_device_col_major,
    int m,
    int n,
    const MpqrOptions& options = {});

} // namespace mpqr

#endif
