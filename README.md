# Mixed-precision preconditioners for CholeskyQR

Welcome!

## 1. About

This repository contains the CUDA implementation and numerical experiments for the paper *Mixed-precision preconditioners for CholeskyQR* by Yuqi Liu and Massimiliano Fasi.

## 2. Testing and figures

Requirements: an NVIDIA GPU, the CUDA Toolkit with cuBLAS, cuSOLVER and cuRAND, and MATLAB for plotting.
The test script loads `nvhpc` with Environment Modules; adjust that line for your environment if needed.

From the repository root, run all experiments:

```bash
bash test.bash
```

The script builds and runs the convergence tests, then rebuilds with `GETTIME=1` for timing.

| Paper figure | Test executable | CSV data | PDF output |
| --- | --- | --- | --- |
| Figure 1 | `test_MPQR_all.exe` | `out_fig1_5iter.csv` | `fig1_5iter.pdf`, `fig1_5iter_legend.pdf` |
| Figure 2 | `test_fig2_condhist.exe` | `out_fig2_condhist.csv` | `fig2_condhist.pdf` |
| Figure 3 | `test_MPQR_all.exe` (`GETTIME=1`) | `out_fig34_timebar.csv` | `fig3_timebar_1e1.pdf` |
| Figure 4 | `test_MPQR_all.exe` (`GETTIME=1`) | `out_fig34_timebar.csv` | `fig4_timebar_1e8.pdf` |

Figure 2 uses `n = 100, 500, 1000`; the timing figures average repeats 2--5.
`tests/test_ez.exe` provides a fixed 5-by-2 smoke test.

After the experiments finish, run in MATLAB from the repository root:

```matlab
addpath('tests/matlab');
plot_time_MPQR
```

The MATLAB script reads the CSV files and exports the PDFs to the repository root.

## 3. Repository structure

```text
MixedPrecisionPreconditionedQR/
├── Makefile
├── make.inc
├── README.md
├── test.bash
├── include/
│   ├── mpqr.hpp
│   ├── utils.hpp
│   └── sketch_matrix.hpp
├── src/
│   ├── Makefile
│   ├── utils.cu
│   ├── sketch_matrix.cu
│   ├── mpqr.cu
│   ├── SCQR.cu
│   ├── mpSCQR.cu
│   ├── mpEVDQR.cu
│   ├── mpLUCQR.cu
│   ├── mpHQR.cu
│   ├── RCQR.cu
│   └── mpRCQR.cu
└── tests/
    ├── Makefile
    ├── gallery_randsvd.cu
    ├── test_MPQR_all.cpp
    ├── test_fig2_condhist.cpp
    ├── test_ez.cpp
    └── matlab/
        └── plot_time_MPQR.m
```

The build generates the static library `lib/libmpqr.a` and the test executables in `tests/`.

## 4. Preconditioners in src/

| Source | Description |
| --- | --- |
| `SCQR.cu` | Forms the Gram matrix and computes a shifted Cholesky preconditioner entirely in FP64. |
| `mpSCQR.cu` | Forms the Gram matrix in FP32, then computes its shifted Cholesky factorization in FP64. |
| `mpEVDQR.cu` | Forms the Gram matrix in FP32 and builds the preconditioner using an FP64 symmetric eigendecomposition. |
| `LUCQR.cu` | Applies pivoted LU and forms the Gram matrix of L, followed by a Cholesky decomposition, to construct a triangular preconditioner. |
| `mpLUCQR.cu` | Uses FP32 pivoted LU and the Gram matrix of L, followed by FP64 Cholesky, to construct a triangular preconditioner. |
| `mpHQR.cu` | Uses the R factor from an FP32 Householder QR factorization as the preconditioner. |
| `RCQR.cu` | Computes a sparse-sign or Gaussian sketch and its QR factorization in FP64 to obtain the preconditioner. |
| `mpRCQR.cu` | Computes a sparse-sign or Gaussian sketch in FP32, then obtains the preconditioner through FP64 QR. |

All methods apply the preconditioner to the tall matrix in FP64.
`mpqr.cu`, `sketch_matrix.cu` and `utils.cu` provide the driver, sketching operations and shared CUDA utilities.
