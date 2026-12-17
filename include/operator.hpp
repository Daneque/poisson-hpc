#pragma once

#include "grid.hpp"

#include <cstddef>
#include <vector>

namespace poisson {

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

    void apply_serial(const std::vector<double>& input,
                      std::vector<double>& output) const;
    double apply_serial_and_dot(const std::vector<double>& input,
                                std::vector<double>& output) const;

private:
    int m_, n_;
    std::size_t stride_, vector_size_;
    double epsilon_, inv_hx2_, inv_hy2_;

    std::vector<double> diagonal_;
    std::vector<double> inverse_diagonal_;
    std::vector<double> rhs_;
};

}
