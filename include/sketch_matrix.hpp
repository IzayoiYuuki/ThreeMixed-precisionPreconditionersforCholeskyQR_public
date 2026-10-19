#ifndef SKETCH_MATRIX_HPP
#define SKETCH_MATRIX_HPP

#include "utils.hpp"

#include <cstdint>
#include <type_traits>

namespace mpqr {
namespace detail {

// Standard sparse-sign/OSNAP-style construction used in this project: every
// column has exactly eight nonzeros at distinct uniformly sampled rows.
inline constexpr int kSignEntriesPerColumn = 8;

template <typename T>
class SignSketch {
    static_assert(std::is_same<T, float>::value ||
                      std::is_same<T, double>::value,
                  "SignSketch supports float and double only");

public:
    SignSketch(CudaContext& context,
               int rows,
               int cols,
               int matrix_columns,
               std::uint64_t seed,
               const T* input,
               T* output);

    SignSketch(const SignSketch&) = delete;
    SignSketch& operator=(const SignSketch&) = delete;

    void apply(CudaContext& context);

private:
    int rows_ = 0;
    int cols_ = 0;
    int matrix_columns_ = 0;

    // CSR is convenient for the custom gather-based multiplication kernel.
    // There are exactly kSignEntriesPerColumn*cols entries.
    DeviceBuffer<int> row_offsets_;
    DeviceBuffer<int> column_indices_;
    DeviceBuffer<T> values_;

    // Construction scratch is retained so all setup kernels remain ordered on
    // the owning stream without forcing a synchronization in the constructor.
    DeviceBuffer<int> row_write_positions_;

    const T* input_ = nullptr;
    T* output_ = nullptr;
};

template <typename T>
class GaussianSketch {
    static_assert(std::is_same<T, float>::value ||
                      std::is_same<T, double>::value,
                  "GaussianSketch supports float and double only");

public:
    GaussianSketch(CudaContext& context,
                   int rows,
                   int cols,
                   int matrix_columns,
                   std::uint64_t seed,
                   const T* input,
                   T* output);

    GaussianSketch(const GaussianSketch&) = delete;
    GaussianSketch& operator=(const GaussianSketch&) = delete;

    void apply(CudaContext& context);

private:
    int rows_ = 0;
    int cols_ = 0;
    int matrix_columns_ = 0;
    CurandGenerator generator_;
    DeviceBuffer<T> values_;
    const T* input_ = nullptr;
    T* output_ = nullptr;
};

} // namespace detail
} // namespace mpqr

#endif
