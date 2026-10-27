#pragma once

#include "grid.hpp"

#include <cstddef>
#include <vector>

namespace poisson {

// Discrete system A*s = rhs for s = v - sin(x+y).
// Only interior nodes are unknowns; boundary values of s are zero.
// The vectors use the Grid's full (M+1)*(N+1) row-major layout.
class PoissonSystem {
public:
    explicit PoissonSystem(const Grid& grid);

    [[nodiscard]] int m() const noexcept { return m_; }
    [[nodiscard]] int n() const noexcept { return n_; }
    [[nodiscard]] std::size_t stride() const noexcept { return stride_; }
    [[nodiscard]] std::size_t vector_size() const noexcept { return vector_size_; }
    [[nodiscard]] double epsilon() const noexcept { return epsilon_; }
    [[nodiscard]] double inv_hx2() const noexcept { return inv_hx2_; }
    [[nodiscard]] double inv_hy2() const noexcept { return inv_hy2_; }

    [[nodiscard]] const std::vector<double>& diagonal() const noexcept {
        return diagonal_;
    }
    [[nodiscard]] const std::vector<double>& inverse_diagonal() const noexcept {
        return inverse_diagonal_;
    }
    [[nodiscard]] const std::vector<double>& rhs() const noexcept {
        return rhs_;
    }

    // Matrix-free five-point stencil. Input must have ZERO boundary values.
    // Output is overwritten at interior nodes and zeroed on the boundary.
    // Input and output must be different vectors of vector_size() elements.
    void apply_serial(const std::vector<double>& input,
                      std::vector<double>& output) const;
    double apply_serial_and_dot(const std::vector<double>& input,
                                std::vector<double>& output) const;

private:
    int m_, n_;
    std::size_t stride_, vector_size_;
    double epsilon_, inv_hx2_, inv_hy2_;

    // Values at boundary positions are zero and are never used as coefficients.
    std::vector<double> diagonal_;
    std::vector<double> inverse_diagonal_;
    std::vector<double> rhs_;
};

} // namespace poisson
